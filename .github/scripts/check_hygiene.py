"""Fail when a tracked text file carries a personal machine path, a token or a stray email.

Generic patterns only: this file is public, so it must not spell out the very names it
guards (an earlier version listed a private email and the developer's user name).

    python .github/scripts/check_hygiene.py [root]
"""

import pathlib
import re
import sys

TEXT_SUFFIXES = {".py", ".md", ".bat", ".sh", ".cff", ".yml", ".yaml", ".txt", ".json", ".cmake"}
SKIP_PARTS = {"goc", "dau_ra", "can_dich", "ban_dich", "__pycache__", ".git"}
# The emails the README publishes on purpose, and GitHub's no-reply addresses.
ALLOWED_EMAILS = {"superkent.bui@gmail.com", "drson.hmu@gmail.com", "noreply@anthropic.com"}
ALLOWED_EMAIL_SUFFIXES = ("@users.noreply.github.com",)

USER_PROFILE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+(?![<%$])[^\\/\s\"'<>]+", re.IGNORECASE)
TOKEN = re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PATIENT_TAG = re.compile(r"PatientName\s*=\s*['\"][^'\"]+['\"]")


def problems(line):
    found = []
    if USER_PROFILE.search(line):
        found.append("user profile path")
    if TOKEN.search(line):
        found.append("access token")
    if PATIENT_TAG.search(line):
        found.append("patient name value")
    for email in EMAIL.findall(line):
        lower = email.lower()
        if lower not in ALLOWED_EMAILS and not lower.endswith(ALLOWED_EMAIL_SUFFIXES):
            found.append(f"email {email}")
    return found


def scan(root):
    hits = []
    for path in sorted(pathlib.Path(root).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            for what in problems(line):
                hits.append(f"{path}:{lineno}: {what}")
    return hits


def main(argv):
    hits = scan(argv[1] if len(argv) > 1 else ".")
    if hits:
        print("HYGIENE VIOLATION:\n" + "\n".join(hits), file=sys.stderr)
        return 1
    print("Hygiene check passed (0 hits).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
