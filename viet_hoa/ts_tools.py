"""
Tools for building a Vietnamese Qt translation (.ts) of 3D Slicer core.

Workflow
  1. split   : read the upstream Slicer_vi.ts, sort every message into a priority
               tier, write source chunks to can_dich/<tier>_<nn>.json
  2. (human / agent) write translations to ban_dich/<same name>.json as
               {"<id>": "<Vietnamese text>"}
  3. build   : merge every ban_dich/*.json into dau_ra/Slicer_vi.ts, refusing any
               translation whose placeholders differ from the source

A message id is the first 12 hex chars of sha1(context \x04 source \x04 comment),
so ids survive re-downloads of the upstream file as long as the text is unchanged.

Only the standard library is used, so the tool runs in any Python 3.9+.
"""

import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET

# Ordered (tier, regex on context name). First match wins; no match -> "t3_khac".
TIER_RULES = [
    ("t4_lap_trinh", r"(Template|^SomeContext$|^Form$|^UtilTest$|^SelfTests$|^CLI_ExecutionModelTour$|^ExtensionWizard|"
                     r"^qMRMLMarkupsTestLine|^vtkMRMLMarkupsTestLineNode$|^qSlicerSettingsDeveloperPanel$|^qMRMLEventLoggerWidget$)"),
    ("t1_giao_dien", r"^(qSlicerMainWindow|qSlicerAppMainWindow|qSlicerApplication|qSlicerCoreApplication|qSlicerApplicationHelper|"
                     r"qSlicerModuleSelectorToolBar|qSlicerMouseModeToolBar|qSlicerViewersToolBar|qMRMLCaptureToolBar|qMRMLMarkupsToolBar.*|"
                     r"qSlicerModuleFinderDialog|qSlicerModulePanel|qSlicerModulesListView|qSlicerAbstractCoreModule|"
                     r"qSlicerDataDialog.*|qSlicerSaveDataDialog|qSlicerDataModule.*|qSlicerIOManager|qSlicerCoreIOManager|"
                     r"qSlicerFileDialog|qSlicerStandardFileDialog|qSlicerSettings.*Panel|Settings|qSlicerAboutDialog|"
                     r"qSlicerErrorReportDialog|qSlicerActionsDialog|qMRMLSliceControllerWidget.*|qMRMLSliceVerticalControllerWidget|"
                     r"qMRMLSliceWidget|qMRMLThreeDViewControllerWidget|qMRMLViewControllerBar.*|qMRMLSliceInformationWidget|"
                     r"qMRMLThreeDViewInformationWidget|qMRMLSubjectHierarchy.*|qSlicerSubjectHierarchy.*|qMRMLNodeComboBox|"
                     r"qMRMLTreeView|qMRMLSceneHierarchyModel|qMRMLSceneViewMenu|DataProbe|QObject|qSlicerWelcomeModule.*|"
                     r"qSlicerExtensions.*|qSlicerWebDownloadWidget|qSlicerWebWidget|qSlicerWebPythonProxy|vtkMRML.*Node|"
                     r"qMRMLSettingsUnitWidget|qMRMLUnitWidget|qSlicerUnits.*|qSlicerViewControllers.*|qMRMLNodeAttributeTable.*)$"),
    ("t2_u_nao", r"^(DICOM.*|qSlicerDICOMExportDialog|Segment.*|qMRMLSegment.*|qSlicerSegment.*|SubjectHierarchyPlugins\..*|"
                 r"qSlicerVolumes.*|qSlicerScalarVolumeDisplayWidget|qSlicerLabelMapVolumeDisplayWidget|qMRMLVolume.*|"
                 r"qMRMLWindowLevelWidget|qMRMLRangeWidget|VolumeDisplayPresets|qSlicerVolumeRendering.*|qSlicer.*RayCast.*|"
                 r"qSlicerGPUMemoryComboBox|qSlicerMultiVolumeRendering.*|qSlicerPresetComboBox|qSlicerShaderPropertyReader|"
                 r"qSlicerMarkups.*|qMRMLMarkups.*|qSlicerSimpleMarkupsWidget|qSlicerModels.*|qMRMLModel.*|qMRMLDisplayNodeWidget|"
                 r"qMRMLClipNode.*|qMRMLScalarsDisplayWidget|qMRMLColor.*|qSlicerColors.*|qSlicerTransforms.*|qMRMLTransform.*|"
                 r"qSlicerCropVolume.*|CropVolumeSequence|ScreenCapture|qMRMLScreenShotDialog|qSlicerReformat.*|"
                 r"qSlicerGeneralizedReformatModule|qSlicerTables.*|qMRMLTable.*|qSlicerTableColumnPropertiesWidget|"
                 r"qSlicerSequences.*|qMRMLSequence.*|qSlicerCameras.*|SampleData|qSlicerExportNodeDialog|"
                 r"qSlicerDTISliceDisplayWidget|qSlicerDiffusion.*|qSlicerCLI.*|qSlicerSceneViews.*|qSlicerScene.*|"
                 r"qSlicerTerminolog.*|qSlicerNodeWriterOptionsWidget|qMRMLSceneFactoryWidget|qSlicerPlots.*|qMRMLPlot.*|"
                 r"qSlicerTexts.*|qMRMLTextWidget|qMRMLROIWidget|ImportItkSnapLabel|VectorToScalarVolume|LineProfile|"
                 r"CLI_(BRAINSFit|BRAINSResample|BRAINSROIAuto|N4ITKBiasFieldCorrection|ResampleScalarVolume|DWIConvert|"
                 r"ResampleDTIVolume|ResampleScalarVectorDWIVolume|ThresholdScalarVolume|MaskScalarVolume|"
                 r"SimpleRegionGrowingSegmentation|RobustStatisticsSegmenter|GrayscaleModelMaker|ModelMaker|ModelToLabelMap|"
                 r"LabelMapSmoothing|SubtractScalarVolumes|AddScalarVolumes|MultiplyScalarVolumes|CastScalarVolume|"
                 r"OrientScalarVolume|GaussianBlurImageFilter|MedianImageFilter|GradientAnisotropicDiffusion|"
                 r"CurvatureAnisotropicDiffusion|HistogramMatching|CheckerBoardFilter|BRAINSDeface|CreateDICOMSeries|"
                 r"FiducialRegistration|MergeModels|ProbeVolumeWithModel|ImageLabelCombine|BRAINSTransformConvert|"
                 r"BRAINSResize|BRAINSStripRotation|BRAINSDWICleanup|VotingBinaryHoleFillingImageFilter|"
                 r"GrayscaleFillHoleImageFilter|GrayscaleGrindPeakImageFilter|ExtractSkeleton|PETStandardUptakeValueComputation|"
                 r"PerformMetricTest))$"),
]
TIER_ORDER = ["t1_giao_dien", "t2_u_nao", "t3_khac", "t4_lap_trinh"]
_COMPILED = [(tier, re.compile(rx)) for tier, rx in TIER_RULES]

# Inside a tier, contexts matching an earlier pattern are translated first
# (the segmentation and volume tools a tumour case uses before CLI help texts).
SUB_PRIORITY = [re.compile(rx) for rx in (
    r"^(Segment|qMRMLSegment|qSlicerSegment|SubjectHierarchyPlugins\.)",
    r"^(qSlicerVolumes|qSlicerScalarVolume|qSlicerLabelMap|qMRMLVolume|qMRMLWindowLevel|VolumeDisplayPresets|"
    r"qSlicerVolumeRendering|qSlicer.*RayCast|qSlicerGPUMemory|qSlicerMultiVolume|qSlicerPresetComboBox|DICOM|qSlicerDICOM)",
    r"^(qSlicerMarkups|qMRMLMarkups|qSlicerSimpleMarkups|qSlicerModels|qMRMLModel|qMRMLDisplayNode|qMRMLClipNode|"
    r"qSlicerTransforms|qMRMLTransform|qSlicerCropVolume|ScreenCapture|qMRMLScreenShot)",
    r"^(?!CLI_)",
)]


def sub_priority(context_name):
    for rank, rx in enumerate(SUB_PRIORITY):
        if rx.search(context_name):
            return rank
    return len(SUB_PRIORITY)


def tier_of(context_name):
    for tier, rx in _COMPILED:
        if rx.search(context_name):
            return tier
    return "t3_khac"


def message_id(context, source, comment=""):
    raw = "\x04".join([context, source, comment or ""]).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def read_messages(ts_path):
    """Return (tree, [dict]) with one dict per <message>, in file order."""
    tree = ET.parse(ts_path)
    out = []
    for ctx in tree.getroot().iter("context"):
        ctx_name = ctx.findtext("name") or ""
        for msg in ctx.findall("message"):
            source = msg.findtext("source") or ""
            comment = msg.findtext("comment") or ""
            tr = msg.find("translation")
            out.append({
                "id": message_id(ctx_name, source, comment),
                "ctx": ctx_name,
                "src": source,
                "cmt": comment,
                "numerus": msg.get("numerus") == "yes",
                "done": tr is not None and tr.get("type") not in ("unfinished", "vanished", "obsolete")
                        and bool((tr.text or "").strip() or len(tr)),
                "_el": msg,
            })
    return tree, out


# ---------------------------------------------------------------- validation
_PCT = re.compile(r"%L?\d+|%n")
_BRACE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*(?:![rsa])?(?::[^{}]*)?\}|\{\d*\}")
_TAG = re.compile(r"</?([A-Za-z][A-Za-z0-9]*)\b[^>]*>")
_ENTITY = re.compile(r"&(?:[A-Za-z]+|#\d+|#x[0-9A-Fa-f]+);")


def _accelerators(text):
    """Count Qt mnemonic markers ('&x'), ignoring '&&' and HTML entities."""
    stripped = _ENTITY.sub("", text).replace("&&", "")
    return len(re.findall(r"&(?=\S)", stripped))


def placeholder_problems(source, translation):
    """List of human-readable problems; empty list means the translation is safe."""
    problems = []
    if not translation.strip():
        return ["bản dịch rỗng"]
    if sorted(_PCT.findall(source)) != sorted(_PCT.findall(translation)):
        problems.append(f"%-placeholder khác nhau: {sorted(_PCT.findall(source))} / {sorted(_PCT.findall(translation))}")
    if sorted(_BRACE.findall(source)) != sorted(_BRACE.findall(translation)):
        problems.append(f"{{}}-placeholder khác nhau: {sorted(_BRACE.findall(source))} / {sorted(_BRACE.findall(translation))}")
    src_tags = sorted(t.lower() for t in _TAG.findall(source))
    tr_tags = sorted(t.lower() for t in _TAG.findall(translation))
    if src_tags != tr_tags:
        problems.append(f"thẻ HTML khác nhau: {src_tags} / {tr_tags}")
    if _accelerators(source) != _accelerators(translation):
        problems.append("số phím tắt '&' khác nhau")
    if source.endswith("\n") != translation.endswith("\n"):
        problems.append("khác nhau ở ký tự xuống dòng cuối")
    return problems


# ---------------------------------------------------------------- split
def split(ts_path, out_dir, max_chars=7000):
    """Write untranslated messages to <out_dir>/<tier>_<nn>.json. Returns {tier: count}."""
    _tree, messages = read_messages(ts_path)
    os.makedirs(out_dir, exist_ok=True)
    by_tier = {t: [] for t in TIER_ORDER}
    seen = set()
    for m in messages:
        if m["id"] in seen:
            continue
        seen.add(m["id"])
        by_tier[tier_of(m["ctx"])].append(m)
    counts = {}
    for tier in TIER_ORDER:
        # sorted() is stable: file order is kept inside one priority rank.
        items = sorted(by_tier[tier], key=lambda m: sub_priority(m["ctx"]))
        counts[tier] = len(items)
        chunk, size, n = [], 0, 1
        for m in items:
            entry = {"id": m["id"], "ctx": m["ctx"], "src": m["src"]}
            if m["cmt"]:
                entry["cmt"] = m["cmt"]
            if m["numerus"]:
                entry["numerus"] = True
            if chunk and size + len(m["src"]) > max_chars:
                _write_chunk(os.path.join(out_dir, f"{tier}_{n:02d}.json"), chunk)
                chunk, size, n = [], 0, n + 1
            chunk.append(entry)
            size += len(m["src"])
        if chunk:
            _write_chunk(os.path.join(out_dir, f"{tier}_{n:02d}.json"), chunk)
    return counts


def _write_chunk(path, entries):
    """A JSON array with one message per line, so a chunk reads like a table."""
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("[\n")
        fh.write(",\n".join(json.dumps(e, ensure_ascii=False) for e in entries))
        fh.write("\n]\n")


# ---------------------------------------------------------------- build
def load_translations(ban_dich_dir):
    merged = {}
    for name in sorted(os.listdir(ban_dich_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(ban_dich_dir, name), encoding="utf-8") as fh:
            data = json.load(fh)
        for key, value in data.items():
            if key in merged and merged[key] != value:
                raise ValueError(f"id {key} có hai bản dịch khác nhau (tệp {name})")
            merged[key] = value
    return merged


def build(ts_path, ban_dich_dir, out_path):
    """Merge translations into a copy of ts_path. Returns a report dict.

    A translation with placeholder problems is NOT written; it is listed in
    report["rejected"] and the message stays unfinished (Slicer shows English).
    """
    tree, messages = read_messages(ts_path)
    translations = load_translations(ban_dich_dir)
    known_ids = {m["id"] for m in messages}
    report = {"total": len(messages), "translated": 0, "rejected": [], "unknown_ids": sorted(set(translations) - known_ids)}
    for m in messages:
        vi = translations.get(m["id"])
        if vi is None:
            if m["done"]:
                report["translated"] += 1
            continue
        forms = vi if isinstance(vi, list) else [vi]
        problems = [p for f in forms for p in placeholder_problems(m["src"], f)]
        if problems:
            report["rejected"].append({"id": m["id"], "ctx": m["ctx"], "src": m["src"], "vi": vi, "problems": problems})
            continue
        el = m["_el"]
        tr = el.find("translation")
        if tr is None:
            tr = ET.SubElement(el, "translation")
        for child in list(tr):
            tr.remove(child)
        tr.attrib.pop("type", None)
        if m["numerus"]:
            tr.text = None
            for f in forms:
                ET.SubElement(tr, "numerusform").text = f
        else:
            tr.text = forms[0]
        report["translated"] += 1
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    body = ET.tostring(tree.getroot(), encoding="unicode")
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write('<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE TS>\n')
        fh.write(body)
        fh.write("\n")
    return report


def coverage_by_tier(ts_path, ban_dich_dir):
    _tree, messages = read_messages(ts_path)
    translations = load_translations(ban_dich_dir) if os.path.isdir(ban_dich_dir) else {}
    stats = {t: [0, 0] for t in TIER_ORDER}
    for m in messages:
        tier = tier_of(m["ctx"])
        stats[tier][1] += 1
        if m["done"] or m["id"] in translations:
            stats[tier][0] += 1
    return stats
