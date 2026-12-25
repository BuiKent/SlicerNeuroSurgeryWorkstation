"""
Guess the clinical role of an imaging series (T1 post-contrast, FLAIR, DTI, ...)
from its name / DICOM SeriesDescription and modality.

Pure Python, no Slicer import, so it is unit-tested outside Slicer.
The guess is only a default: the dock lets the user change every role.
"""

import re

# Role id -> label shown to the doctor (Vietnamese UI text).
ROLE_LABELS = {
    "T1C": "T1 có thuốc",
    "T1": "T1 trước tiêm",
    "T2": "T2",
    "FLAIR": "FLAIR",
    "DWI": "DWI",
    "ADC": "ADC",
    "DTI": "DTI (bó sợi)",
    "SWI": "SWI / SWAN / T2*",
    "TOF": "TOF-MRA",
    "PERF": "Tưới máu",
    "CT": "CT",
    "CTA": "CT mạch",
    "KHAC": "Khác",
}
ROLE_ORDER = list(ROLE_LABELS)

_CONTRAST = r"(\+\s*c\b|\bc\s*\+|\bpost\b|\bgad|\bgd\b|\+\s*gd|contrast|\bce\b|_c\b|\bc\b(?=\s*$)|thuốc|tang cuong|tăng cường)"
_T1 = r"(\bt1|bravo|mprage|mp\s*rage|spgr|fspgr|\btfl\b|vibe|\bfl3d\b|space\s*t1)"

# Ordered (role, pattern). Specific roles come before the generic ones they contain:
# FLAIR before T2, T1C before T1, DTI/ADC before DWI, SWI (T2*) before T2.
_MR_RULES = [
    ("DTI", r"(\bdti\b|tensor|tracto|\bdir(ection)?s?\b|\d+\s*dir|\bhardi\b|\bdsi\b)"),
    ("ADC", r"(\badc\b|apparent)"),
    ("DWI", r"(\bdwi\b|diffusion|\btrace\b|\bb\s*=?\s*1000\b|- as dwi volume)"),
    ("PERF", r"(perf|\bdsc\b|\bdce\b|\basl\b|rcbv|\bcbf\b)"),
    # \bswi\w*: Siemens "t2_swi3d_tra_p2" (archive, 2026-12-03) has no word break after swi.
    ("SWI", r"(\bswi\w*|\bswan\b|t2\s*\*|t2star|\bhemo|\bsusc)"),
    ("TOF", r"(\btof\b|\bmra\b|angio|\b3d\s*tof)"),
    # \bt2f\b, \bt1c\b, t1ce: BraTS file naming (t2f = FLAIR, t1c = post-contrast, t1n = native).
    ("FLAIR", r"(flair|\bdark\s*fluid\b|\btirm\b|\bt2f\b)"),
    ("T1C", r"\bt1c\b|\bt1ce\b|" + _T1 + r".*" + _CONTRAST + r"|" + _CONTRAST + r".*" + _T1),
    ("T1", _T1),
    ("T2", r"(\bt2\b|t2w|\bt2_|\bt2\s|\btse\b|\bfse\b|\bspace\b)"),
]


# Explicitly pre-contrast. Checked on the raw text, before "-" becomes a space:
# "3D AX T1 BRAVO C-" (GE, cases on this machine) would otherwise read as "... c" = contrast.
_NO_CONTRAST = r"(\bc\s*-(?![\w+])|\bpre\b|pre[\s_-]?contrast|without|w/o|non[\s_-]?contrast|trước tiêm|không thuốc)"
# T1-weighted FLAIR (GE "Sag T1 FLAIR", TI about 700-800 ms) is a T1 sequence, not T2-FLAIR.
_T1_FLAIR = r"\bt1\w*\s*flair"


def guess_role(name, modality=""):
    """Return a role id from ROLE_LABELS for a series name and DICOM modality."""
    raw = (name or "").lower()
    # "_" and "-" separate words in DICOM descriptions (MPRAGE_GD, t1-ce) but are
    # word characters for \b, so turn them into spaces first.
    text = re.sub(r"[_\-]+", " ", raw)
    modality = (modality or "").upper()
    if modality == "CT":
        return "CTA" if re.search(r"(\bcta\b|angio|\bmạch\b)", text) else "CT"
    no_contrast = re.search(_NO_CONTRAST, raw) is not None
    if re.search(_T1_FLAIR, text):
        return "T1C" if re.search(_CONTRAST, text) and not no_contrast else "T1"
    for role, pattern in _MR_RULES:
        if re.search(pattern, text):
            if role == "T1C" and no_contrast:
                return "T1"
            return role
    if not modality and re.search(r"(\bct\b|\bhu\b)", text):
        return "CT"
    return "KHAC"


def best_volume_for_role(candidates, role):
    """Pick one volume among candidates [(volume_id, role, n_voxels)] for a role.

    The largest matching volume wins: thin 3D acquisitions have more voxels than
    2D thick-slice ones, and they are the ones worth segmenting on.
    Returns None when no candidate has that role.
    """
    matching = [c for c in candidates if c[1] == role]
    if not matching:
        return None
    return max(matching, key=lambda c: c[2])[0]
