"""Tests for .github/scripts/check_hygiene.py (plain Python)."""

import importlib.util
import os
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(os.path.dirname(HERE), ".github", "scripts", "check_hygiene.py")
_spec = importlib.util.spec_from_file_location("check_hygiene", SCRIPT)
hygiene = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hygiene)


# Bad samples are put together at run time: written out whole they would make this file
# fail the repository scan below.
AT = "@"
PROFILE = "C:" + "\\Users\\" + "Someone\\Desktop"
TOKEN = "gh" + "p_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
STRAY = "a.b" + AT + "hospital.vn"
OTHER = "x.y" + AT + "example.org"
PATIENT = "Patient" + "Name = 'NGUYEN VAN A'"


class HygieneTest(unittest.TestCase):
    def test_flags_profile_paths_tokens_stray_emails_and_patient_values(self):
        self.assertEqual(hygiene.problems(f'p = r"{PROFILE}"'), ["user profile path"])
        self.assertEqual(hygiene.problems(f"t = '{TOKEN}'"), ["access token"])
        self.assertEqual(hygiene.problems(f"contact: {STRAY}"), [f"email {STRAY}"])
        self.assertEqual(hygiene.problems(PATIENT), ["patient name value"])

    def test_leaves_placeholders_and_published_addresses_alone(self):
        for line in (r"C:\Users\<TenMay>\.slicerrc.py", r"%USERPROFILE%\.slicerrc.py",
                     "Contact: superkent.bui@gmail.com", "PayPal drson.hmu@gmail.com",
                     "233896300+BuiKent@users.noreply.github.com"):
            self.assertEqual(hygiene.problems(line), [], line)

    def test_scan_reports_file_and_line(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "note.md"), "w", encoding="utf-8") as fh:
                fh.write(f"ok line\nwrite to {OTHER}\n")
            self.assertEqual(hygiene.scan(root), [f"{os.path.join(root, 'note.md')}:2: email {OTHER}"])

    def test_the_repository_itself_is_clean(self):
        self.assertEqual(hygiene.scan(os.path.dirname(HERE)), [])


if __name__ == "__main__":
    unittest.main()
