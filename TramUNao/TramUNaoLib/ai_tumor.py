"""
Pure-Python rules for the one-click AI tumour segmentation (MONAIAuto3DSeg BraTS models).

No Slicer import, so it is unit-tested outside Slicer. TramUNao.py does the scene work.
"""

import re

# (key, label shown to the doctor, MONAIAuto3DSeg model id prefix). First entry is the default.
TUMOR_MODELS = [
    ("GLI", "U thần kinh đệm (glioma)", "brats-gli"),
    ("MEN", "U màng não", "brats-men"),
    ("MET", "U di căn", "brats-met"),
]

# The inputs every MONAIAuto3DSeg BraTS model declares (Resources/Models.json, 2026-12-01).
# Used to pick the default reference before a model is loaded.
BRATS_INPUTS = [
    {"title": "Input T2F volume", "namePattern": "*t2f*"},
    {"title": "Input T1C volume", "namePattern": "*t1c*"},
    {"title": "Input T1N volume", "namePattern": "*t1n*"},
    {"title": "Input T2W volume", "namePattern": "*t2w*"},
]

# BraTS input file patterns -> TramUNao series role.
_INPUT_PATTERN_ROLES = [
    ("t2f", "FLAIR"),
    ("flair", "FLAIR"),
    ("t1c", "T1C"),
    ("t1n", "T1"),
    ("t2w", "T2"),
]

# When a series is missing, the closest contrast stands in (reported to the doctor).
FALLBACK_ROLES = {
    "FLAIR": ("T2",),
    "T2": ("FLAIR",),
    "T1": ("T1C",),
    "T1C": ("T1",),
}

# The BraTS inference script merges the three output channels into one labelmap:
# 1 = tumour core without enhancement (necrosis), 2 = oedema, 3 = enhancing tumour.
BRATS_LABEL_TARGETS = {
    1: "Hoại tử",
    2: "Phù quanh u",
    3: "U ngấm thuốc",
}

_NAME_TARGETS = [
    (r"necro|core|netc|ncr", "Hoại tử"),
    (r"edema|oedema|snfh|\bed\b", "Phù quanh u"),
    (r"enhanc|\bet\b|neoplasm|tumou?r", "U ngấm thuốc"),
]


def model_id(models, prefix):
    """Newest non-deprecated model id whose id starts with '<prefix>-v', or None."""
    for model in models:
        if model["id"].startswith(prefix + "-v") and not model.get("deprecated"):
            return model["id"]
    return None


def role_for_input(model_input):
    """TramUNao role for one model input dict ({"title", "namePattern"}), or None."""
    text = f"{model_input.get('namePattern', '')} {model_input.get('title', '')}".lower()
    for pattern, role in _INPUT_PATTERN_ROLES:
        if pattern in text:
            return role
    return None


def plan_inputs(model_inputs, available_roles):
    """Decide which series feeds each model input.

    Returns a list of (wanted_role, used_role) in model input order; used_role is None
    when neither the role nor its stand-in is available.
    """
    available = set(available_roles)
    plan = []
    for model_input in model_inputs:
        wanted = role_for_input(model_input)
        if wanted is None:
            plan.append((None, None))
            continue
        used = wanted if wanted in available else None
        if used is None:
            used = next((r for r in FALLBACK_ROLES.get(wanted, ()) if r in available), None)
        plan.append((wanted, used))
    return plan


def missing_roles(plan):
    """Roles with no series at all, in plan order (the AI cannot run)."""
    return [wanted or "?" for wanted, used in plan if used is None]


def substitutions(plan):
    """[(wanted, used)] where a stand-in series was used."""
    return [(wanted, used) for wanted, used in plan if used is not None and used != wanted]


def extent_of_resection(pre_ml, post_ml):
    """Percent of the pre-operative volume no longer present after surgery, or None when
    there was nothing before. Growth after surgery gives a negative value, not a clamp:
    the doctor has to see it."""
    if pre_ml is None or post_ml is None or pre_ml <= 0:
        return None
    return 100.0 * (pre_ml - post_ml) / pre_ml


def order_examinations(examinations):
    """Sort [(date "YYYYMMDD" or "", payload)] oldest first; undated ones keep their order
    after the dated ones."""
    dated = sorted((e for e in examinations if e[0]), key=lambda e: e[0])
    return dated + [e for e in examinations if not e[0]]


def display_date(dicom_date):
    """"20261019" -> "19/10/2026"; anything else unchanged."""
    text = (dicom_date or "").strip()
    if len(text) == 8 and text.isdigit():
        return f"{text[6:8]}/{text[4:6]}/{text[0:4]}"
    return text


def target_for_ai_segment(label_value, name=""):
    """TramUNao segment name for one AI output segment, or None to drop it."""
    if label_value in BRATS_LABEL_TARGETS:
        return BRATS_LABEL_TARGETS[label_value]
    text = (name or "").lower()
    for pattern, target in _NAME_TARGETS:
        if re.search(pattern, text):
            return target
    return None
